//! Shared mechanics for scalar and vector episode statistics wrappers.

use num_traits::ToPrimitive;

use crate::{GymnasiumError, Result, env::Info};

pub(super) fn checked_next_length(
    length: u64,
    error: impl FnOnce() -> GymnasiumError,
) -> Result<u64> {
    length.checked_add(1).ok_or_else(error)
}

/// Adds a reward converted to `f64`; an unavailable conversion contributes `0.0`.
/// Floating-point NaN converts successfully and remains NaN in the accumulated return.
pub(super) fn add_reward<R: ToPrimitive>(episode_return: &mut f64, reward: &R) {
    *episode_return += reward.to_f64().unwrap_or(0.0);
}

pub(super) fn episode_info(episode_return: f64, episode_length: u64) -> Info {
    let mut episode = Info::new();
    episode.insert("r", episode_return);
    episode.insert("l", episode_length);
    episode
}
