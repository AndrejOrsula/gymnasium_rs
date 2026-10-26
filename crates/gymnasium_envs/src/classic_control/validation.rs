//! Shared configuration validation and RNG construction.

use gymnasium_core::{GymnasiumError, GymnasiumResult};
use rand::rngs::StdRng;
use std::ops::RangeInclusive;

/// Validate one finite configuration scalar at the env's owning interface
/// ([`gymnasium_core::Env::new`]), so junk values fail before any state exists.
pub(crate) fn validate_finite_config(
    env_name: &str,
    field: &str,
    value: f64,
) -> GymnasiumResult<()> {
    if !value.is_finite() {
        return Err(GymnasiumError::InvalidConfigError(format!(
            "{env_name} {field} must be finite, got {value}",
        )));
    }
    Ok(())
}

/// Validate a configured state value that is published directly as an `f32` observation: it must
/// be finite AND inside the `f32` range, since a finite `f64` beyond it would reach the caller as
/// an infinity outside the observation space.
pub(crate) fn validate_observable_config(
    env_name: &str,
    field: &str,
    value: f64,
) -> GymnasiumResult<()> {
    if !value.is_finite() || !(value as f32).is_finite() {
        return Err(GymnasiumError::InvalidConfigError(format!(
            "{env_name} {field} must be finite and within the f32 observation range, got {value}",
        )));
    }
    Ok(())
}

/// Validate a `[low, high)` reset-draw range at the env's owning interface:
/// finite, non-empty, and inside the inclusive state `domain` that the env's
/// declared observation space bounds.
///
/// The domain check goes beyond upstream Python Gymnasium (which forwards any
/// ordered bounds to its RNG): every configuration this crate accepts must
/// reset to observations inside the declared observation space, so ranges that
/// could draw an out-of-space state are rejected here instead of producing
/// metadata-inconsistent episodes later.
pub(crate) fn validate_reset_range(
    env_name: &str,
    low: f64,
    high: f64,
    domain: RangeInclusive<f64>,
) -> GymnasiumResult<()> {
    validate_finite_config(env_name, "reset_low", low)?;
    validate_finite_config(env_name, "reset_high", high)?;
    if low >= high {
        return Err(GymnasiumError::InvalidConfigError(format!(
            "{env_name} reset_low must be smaller than reset_high ({low} >= {high})",
        )));
    }
    if low < *domain.start() || high > *domain.end() {
        return Err(GymnasiumError::InvalidConfigError(format!(
            "{env_name} reset bounds [{low}, {high}) must stay within the state domain \
                [{}, {}] declared by the observation space",
            domain.start(),
            domain.end(),
        )));
    }
    Ok(())
}

/// Validate one initial-state field at the env's owning interface: finite and
/// inside its inclusive per-field state domain, so a configured initial state
/// always resets to an observation inside the declared observation space.
pub(crate) fn validate_state_field(
    env_name: &str,
    field: &str,
    value: f64,
    domain: RangeInclusive<f64>,
) -> GymnasiumResult<()> {
    if !value.is_finite() || !domain.contains(&value) {
        return Err(GymnasiumError::InvalidConfigError(format!(
            "{env_name} initial_state {field} must be a finite value within [{}, {}], got {value}",
            domain.start(),
            domain.end(),
        )));
    }
    Ok(())
}

/// Construct the per-env RNG: a seeded `StdRng` when a seed is given, else one
/// seeded from OS entropy. Shared so the seeding policy lives in one place.
///
/// `StdRng` (not `SmallRng`) is used deliberately: `SmallRng` is documented by
/// `rand` as non-portable (it picks a different algorithm per target word
/// size), so the same seed would diverge between native and wasm32 builds.
/// `StdRng` is portable/reproducible across all targets.
pub(crate) fn seeded_rng(seed: Option<u64>) -> StdRng {
    use rand::SeedableRng;

    seed.map_or_else(rand::make_rng::<StdRng>, StdRng::seed_from_u64)
}
