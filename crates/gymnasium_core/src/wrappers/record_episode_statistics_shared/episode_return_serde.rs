//! Serde adapters for episode-return snapshots.

mod episode_return;
use episode_return::EpisodeReturn;

/// `#[serde(with)]` adapter for per-lane returns.
pub(in crate::wrappers) mod lanes;
/// `#[serde(with)]` adapter for one return.
pub(in crate::wrappers) mod single;
